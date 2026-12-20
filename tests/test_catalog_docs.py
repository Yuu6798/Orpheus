"""`orpheus docs`: カタログの ID の資料から、その道具に触れる節だけを読む。見出しの一覧・節の名指し・字数の上限・--text。"""
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from orpheus_catalog import capabilities_cli, docs_reader
from orpheus_catalog.capability_catalog import build_catalog, get_item

ROOT = Path(__file__).resolve().parents[1]
MATCHED_BY = {"heading", "body", "link", "steps", "whole_file", "none"}

SAMPLE = """# 見本

前書き。

## 準備（`mv sample prep`）

準備の本文。`mv sample draw` はここでは触れるだけ。

```sh
# 囲みの中の行は見出しにしない
uv run mv sample prep
```

~~~
## これも見出しではない
~~~

### 細かい準備

細部。

## 描く

描く本文。

| 操作 | 内容 |
|---|---|
| `paint.base` | 下地を塗る |
| `paint.line` | 線を描く |

## 描く前に

確かめること。
"""


@pytest.fixture(scope="module")
def catalog():
    return build_catalog()


@pytest.fixture
def sample_root(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "sample.md").write_text(SAMPLE, encoding="utf-8")
    monkeypatch.setenv(docs_reader.ROOT_ENV, str(tmp_path))
    return tmp_path


def _main(capsys, *argv):
    code = capabilities_cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured


def _json(capsys, *argv):
    code, captured = _main(capsys, *argv)
    return code, json.loads(captured.out if code == 0 else captured.err)


def _items(catalog):
    return [*catalog["capabilities"], *catalog["workflows"]]


def _command(*argv, docs="docs/sample.md"):
    return {"id": "mv." + ".".join(argv[1:]), "kind": "command", "entrypoint": {"argv": list(argv), "docs": docs}}


def _need_model3d(catalog):
    if not catalog["components"]["model3d"]["available"]:
        pytest.skip("model3d の登録表が無い環境（--extra model3d で同期する）")


# ---------------------------------------------------------------- 実際のカタログと資料

def test_normalizing_a_document_keeps_its_identity_and_other_cache_independent():
    first = docs_reader.parse_document("docs/example.md", "# ＭＶ\n\nLyric Motion\n")
    same = docs_reader.parse_document(first.file, first.text)
    assert first == same
    lines = first.normalized
    assert lines == tuple(docs_reader.normalize(line) for line in first.lines)
    assert first.normalized is lines
    assert same == first and same.normalized == lines and same.normalized is not lines
    assert "_norm_cache" not in repr(first)


def test_every_catalog_item_points_to_an_existing_docs_file(catalog):
    items = _items(catalog)
    with_docs = [item for item in items if docs_reader.item_docs(item)]
    if all(component["available"] for component in catalog["components"].values()):
        assert len(with_docs) == len(items)
    assert len(with_docs) >= 10
    for item in with_docs:
        file = docs_reader.item_docs(item)
        assert re.fullmatch(r"docs/[A-Za-z0-9_./-]+\.md", file) and ".." not in file, item["id"]
        assert (ROOT / file).is_file(), (item["id"], file)


def test_every_catalog_item_gives_an_excerpt_no_larger_than_its_file(catalog, monkeypatch, capsys):
    monkeypatch.setattr(capabilities_cli, "build_catalog", lambda: catalog)    # 項目ごとにカタログを組み直さない
    for item in _items(catalog):
        if not docs_reader.item_docs(item):
            continue
        code, envelope = _json(capsys, "--compact", "docs", item["id"])
        assert code == 0 and envelope["ok"] is True, (item["id"], envelope)
        result = envelope["result"]
        assert result["schema_version"] == "orpheus-docs-excerpt/0.1" and result["id"] == item["id"]
        assert result["matched_by"] in MATCHED_BY
        assert result["chars_total"] == sum(section["chars"] for section in result["sections"])
        assert result["chars_total"] <= result["file_chars"], item["id"]
        assert result["chars_total"] <= docs_reader.DEFAULT_MAX_CHARS, item["id"]
        assert result["truncated"] is bool(result["more"])
        lines = set((ROOT / result["file"]).read_text(encoding="utf-8").split("\n"))
        for section in result["sections"]:
            assert len(section["text"]) == section["chars"]
            assert all(line in lines for line in section["text"].split("\n")), (item["id"], section["line"])
        if result["matched_by"] == "none":
            assert result["sections"] == [] and result["toc"]


def test_check_animation_is_found_by_its_heading(catalog):
    _need_model3d(catalog)
    result = docs_reader.excerpt_for_item(get_item(catalog, "model3d.check.animation"))
    assert result["matched_by"] == "heading" and result["terms"] == ["check.animation"]
    first = result["sections"][0]
    assert first["heading"] == "動きを検品する（check.animation）"            # 見出しはバッククォートを除いて返す
    assert first["text"].startswith("## 動きを検品する（`check.animation`）")
    assert result["file"] == "docs/model3d/motion.md"
    lines = (ROOT / result["file"]).read_text(encoding="utf-8").split("\n")
    assert lines[first["line"] - 1] == "## 動きを検品する（`check.animation`）"
    assert result["chars_total"] <= docs_reader.DEFAULT_MAX_CHARS < result["file_chars"]
    assert result["file_chars"] == len("\n".join(lines))
    total = sum(len(p.read_text(encoding="utf-8")) for p in (ROOT / "docs/model3d").glob("*.md"))
    assert result["chars_total"] < total / 10


def test_model3d_guide_lists_all_chapters_and_routes_each_id_once(catalog):
    _need_model3d(catalog)
    index = docs_reader.load_document("docs/model3d.md")
    files = {p.relative_to(ROOT).as_posix() for p in (ROOT / "docs/model3d").glob("*.md")}
    assert files and set(docs_reader._chapter_paths(index)) == files
    for item in _items(catalog):
        if docs_reader.item_docs(item) != index.file:
            continue
        key = (item.get("entrypoint") or {}).get("recipe_operation") or item["id"]
        paths = docs_reader._chapter_paths(index, key)
        assert len(paths) == 1, item["id"]
        excerpt = docs_reader.excerpt_for_item(item)
        assert excerpt["file"] == paths[0] == docs_reader.toc_for_item(item)["file"]
        assert excerpt["sections"] and excerpt["matched_by"] != "none"


def test_model3d_legacy_path_resolves_sections_to_physical_chapters():
    index = "docs/model3d.md"
    heading = "動きを検品する（check.animation）"
    old = docs_reader.section_excerpt(index, heading)
    current = docs_reader.section_excerpt("docs/model3d/motion.md", heading)
    assert old == current and old["matched_by"] == "exact"
    result = docs_reader.toc_for_path(index)
    row, = (row for row in result["toc"] if row["heading"] == heading)
    assert row["file"] == current["file"] and row["line"] == current["sections"][0]["line"]
    assert f'{row["file"]}:{row["line"]} ' in docs_reader.render_text(result)


def test_model3d_chapter_links_stay_local_and_ignore_fenced_examples():
    table = """# Index
| [x](model3d/body.md) | `check.body` |
| [y](model3d/other.md) | `check.body_size` |
| [outside](model3d/../../outside.md) | `check.body` |
| [not Markdown](model3d/run.py) | `check.body` |
| [external](https://example.org/model3d/test.md) | `check.body` |
~~~
| [example](model3d/example.md) | `check.body` |
~~~
"""
    doc = docs_reader.parse_document("docs/model3d.md", table)
    assert docs_reader._chapter_paths(doc) == ["docs/model3d/body.md", "docs/model3d/other.md"]
    assert docs_reader._chapter_paths(doc, "check.body") == ["docs/model3d/body.md"]
    assert docs_reader._chapter_paths(docs_reader.parse_document("docs/other.md", table)) == []


def test_character_guide_explains_how_to_start_and_record_a_decision(catalog):
    result = docs_reader.excerpt_for_item(get_item(catalog, "workflow.character_3d"))
    text = result["sections"][0]["text"]
    assert result["matched_by"] == "heading"
    assert all(term in text for term in ("model3d semantic check", "model3d plan", "model3d run", "needs_review", "人が判断"))


def test_model3d_table_excerpt_does_not_expand_to_unrelated_operations(catalog):
    _need_model3d(catalog)
    result = docs_reader.excerpt_for_item(get_item(catalog, "model3d.mesh.import"))
    text = result["sections"][0]["text"]
    assert "| `mesh.import` |" in text and "mesh.import_parts" not in text and "mesh.weld" not in text


def test_a_table_row_match_carries_the_table_header(catalog):
    """表の行で当たる model3d の操作を 1 つ見つけて、表の見出し行と区切り行が付くことを確かめる。"""
    _need_model3d(catalog)
    for item in catalog["capabilities"]:
        operation = (item.get("entrypoint") or {}).get("recipe_operation")
        if not operation:
            continue
        result = docs_reader.excerpt_for_item(item)
        tables = [section for section in result["sections"]
                  if result["matched_by"] in {"body", "link"} and section["text"].startswith("|")]
        if tables:
            break
    else:
        pytest.fail("表の行で当たる model3d の操作が見つからない")
    lines = (ROOT / result["file"]).read_text(encoding="utf-8").split("\n")
    table = tables[0]
    shown = table["text"].split("\n")
    assert re.fullmatch(r"\|?[\s:|-]+\|?", shown[1]) and "-" in shown[1]        # 区切り行
    row = lines[table["line"] - 1]                                                # line は当たった行
    assert row in shown[2:] and operation in row
    header = table["line"] - 1
    while header > 0 and lines[header - 1].startswith("|"):
        header -= 1
    end = table["line"]
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    assert shown[0] == lines[header] and shown[1] == lines[header + 1]           # その表の見出し行と区切り行
    assert all(line in lines[header:end] for line in shown)
    assert len(table["text"]) < len("\n".join(lines[header:end]))                # 表の全体は出さない


def test_most_model3d_operations_are_found_by_heading_or_body(catalog):
    """当たり方の集計。model3d の操作は 9 割以上が見出し・本文・一覧の行のリンクで当たる（2026-12-01 の実測は 151 件すべて）。"""
    _need_model3d(catalog)
    operations = [item for item in catalog["capabilities"] if (item.get("entrypoint") or {}).get("recipe_operation")]
    counts = Counter(docs_reader.excerpt_for_item(item)["matched_by"] for item in operations)
    assert len(operations) >= 100
    assert (counts["heading"] + counts["body"] + counts["link"]) / len(operations) >= 0.9, counts


def test_mv_commands_use_the_argv_phrase_and_workflows_fit_whole_files(catalog):
    join = docs_reader.excerpt_for_item(get_item(catalog, "mv.deliver.join"))
    assert join["terms"] == ["mv deliver join"] and join["matched_by"] == "heading"
    assert "mv deliver join" in join["sections"][0]["heading"]
    one_image = docs_reader.excerpt_for_item(get_item(catalog, "workflow.one_image"))
    assert one_image["matched_by"] == "whole_file" and one_image["terms"] == []
    assert one_image["chars_total"] <= one_image["file_chars"] <= docs_reader.DEFAULT_MAX_CHARS
    assert one_image["sections"][0]["line"] == 1 and one_image["sections"][0]["heading_path"] == []


def test_refinish_starter_and_recipe_fit_one_lookup(catalog, monkeypatch, capsys):
    monkeypatch.setattr(capabilities_cli, "build_catalog", lambda: catalog)
    code, output = _main(capsys, "search", "既存の動画を背景にして仕上げ直す", "--brief", "--limit", "3")
    assert code == 0
    goal = json.loads(output.out)["result"]["results"][0]
    assert goal["id"] == "workflow.video_refinish"
    assert goal["docs"] == "docs/recipes/video-refinish.md"
    code, output = _main(capsys, "docs", goal["id"], "--text")
    assert code == 0
    text = output.out
    assert (ROOT / goal["docs"]).read_text(encoding="utf-8").strip() in text
    for command in goal["starters"][0]:
        assert " ".join(command).replace("PROJECT_DIR/", "P/") in text
    for term in ("BT.601", "normalize_bt709", "mv deliver join", "H.264"):
        assert term in text


def test_timeline_lookup_starts_with_the_render_steps_before_optional_hooks(catalog):
    for command in ("mv.fx.timeline.plan", "mv.fx.timeline.render"):
        result = docs_reader.excerpt_for_item(get_item(catalog, command), max_chars=850)
        first = result["sections"][0]["text"]
        assert "recipes/video-refinish.md" in first
        assert "mv fx timeline plan" in first and "--start 5 --duration 1" in first
        assert "mv deliver join" in first and "--hooks" in first


def test_text_output_for_a_real_command(catalog, monkeypatch, capsys):
    monkeypatch.setattr(capabilities_cli, "build_catalog", lambda: catalog)
    code, captured = _main(capsys, "docs", "mv.deliver.join", "--text")
    assert code == 0
    first, second = captured.out.split("\n")[:2]
    assert re.fullmatch(r"<!-- docs/deliver\.md:\d+ .*mv deliver join.* -->", first)
    assert second.startswith("#") and "`mv deliver join`" in second


# ---------------------------------------------------------------- 見本の資料（ORPHEUS_DOCS_ROOT）

def test_toc_skips_hashes_inside_fences(sample_root, capsys):
    code, envelope = _json(capsys, "docs", "docs/sample.md", "--toc")
    assert code == 0
    result = envelope["result"]
    assert result["schema_version"] == "orpheus-docs-toc/0.1" and result["file"] == "docs/sample.md"
    assert [(row["level"], row["heading"]) for row in result["toc"]] == [
        (1, "見本"), (2, "準備（mv sample prep）"), (3, "細かい準備"), (2, "描く"), (2, "描く前に")]
    lines = SAMPLE.split("\n")
    for row in result["toc"]:
        assert lines[row["line"] - 1].startswith("#" * row["level"] + " ")
    by_heading = {row["heading"]: row for row in result["toc"]}
    prep = docs_reader.section_excerpt("docs/sample.md", "準備（mv sample prep）")["sections"][0]
    assert by_heading["準備（mv sample prep）"]["chars"] == prep["chars"]       # 下位の節を含む字数
    assert "### 細かい準備" in prep["text"] and "## 描く" not in prep["text"]
    assert by_heading["見本"]["chars"] == len(SAMPLE.rstrip("\n"))


def test_section_exact_partial_and_ambiguous(sample_root, capsys):
    code, envelope = _json(capsys, "docs", "docs/sample.md", "--section", "  準備（`mv sample prep`） ")
    assert code == 0 and envelope["result"]["matched_by"] == "exact"
    result = envelope["result"]
    assert "id" not in result and result["section"] == "準備（mv sample prep）"
    assert result["sections"][0]["heading_path"] == ["見本", "準備（mv sample prep）"]
    assert result["sections"][0]["line"] == 5 and result["truncated"] is False and result["more"] == []

    code, envelope = _json(capsys, "docs", "docs/sample.md", "--section", "描く")        # 完全一致を部分一致より先に
    assert code == 0 and envelope["result"]["matched_by"] == "exact"
    assert envelope["result"]["sections"][0]["heading"] == "描く"

    code, envelope = _json(capsys, "docs", "docs/sample.md", "--section", "細かい")
    assert code == 0 and envelope["result"]["matched_by"] == "partial"
    assert envelope["result"]["sections"][0]["heading"] == "細かい準備"

    code, envelope = _json(capsys, "docs", "docs/sample.md", "--section", "描")
    assert code == 2 and envelope["error"]["code"] == "AMBIGUOUS_SECTION" and envelope["error"]["retryable"] is True
    assert [row["heading"] for row in envelope["error"]["details"]["candidates"]] == ["描く", "描く前に"]

    code, envelope = _json(capsys, "docs", "docs/sample.md", "--section", "無い見出し")
    assert code == 2 and envelope["error"]["code"] == "NOT_FOUND"

    code, envelope = _json(capsys, "docs", "docs/sample.md", "--section", "これも見出しではない")
    assert code == 2 and envelope["error"]["code"] == "NOT_FOUND"                     # 囲みの中の ## は見出しでない


@pytest.mark.parametrize("path", ["README.md", "docs/../README.md", "../docs/sample.md", "/etc/passwd",
                                  "docs/sample.txt", "docs", "docs\\..\\AGENTS.md", "C:/docs/sample.md"])
def test_paths_outside_docs_are_rejected(sample_root, capsys, path):
    code, envelope = _json(capsys, "docs", path, "--section", "見本")
    assert code == 2 and envelope["error"]["code"] == "BAD_DOCS_PATH"


def test_missing_files_docs_and_ids(sample_root, tmp_path, monkeypatch, capsys):
    code, envelope = _json(capsys, "docs", "docs/missing.md", "--section", "見本")
    assert code == 2 and envelope["error"]["code"] == "NOT_FOUND"
    code, envelope = _json(capsys, "docs", "mv.no-such-command")
    assert code == 2 and envelope["error"]["code"] == "NOT_FOUND"
    code, envelope = _json(capsys, "docs", "docs/sample.md")                          # パスだけでは全体を出さない
    assert code == 2 and envelope["error"]["code"] == "ARGUMENT_ERROR"
    code, envelope = _json(capsys, "docs", "docs/sample.md", "--section", "見本", "--max-chars", "0")
    assert code == 2 and envelope["error"]["code"] == "BAD_MAX_CHARS"
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv(docs_reader.ROOT_ENV, str(empty))
    code, envelope = _json(capsys, "docs", "docs/sample.md", "--section", "見本")
    assert code == 2 and envelope["error"]["code"] == "DOCS_NOT_FOUND" and envelope["error"]["retryable"] is False


def test_text_output_has_one_comment_line_per_section(sample_root, capsys):
    code, captured = _main(capsys, "docs", "docs/sample.md", "--section", "描く", "--text")
    assert code == 0
    lines = captured.out.split("\n")
    assert lines[0] == "<!-- docs/sample.md:22 見本 > 描く -->"
    assert lines[1] == "## 描く"
    assert "| `paint.line` | 線を描く |" in lines
    assert not captured.out.lstrip().startswith("{")                                  # JSON の封筒ではない


def test_heading_body_and_word_dropping(sample_root):
    prep = docs_reader.excerpt_for_item(_command("mv", "sample", "prep"))
    assert prep["matched_by"] == "heading" and prep["sections"][0]["heading"] == "準備（mv sample prep）"

    draw = docs_reader.excerpt_for_item(_command("mv", "sample", "draw"))            # 本文にだけある
    assert draw["matched_by"] == "body"
    assert [section["heading"] for section in draw["sections"]] == ["準備（mv sample prep）"]

    longer = docs_reader.excerpt_for_item(_command("mv", "sample", "prep", "extra"))  # 末尾の語を落として当てる
    assert longer["terms"] == ["mv sample prep extra", "mv sample prep"] and longer["matched_by"] == "heading"

    broad = docs_reader.excerpt_for_item(_command("mv", "sample", "nothing", "here"))  # "mv sample" までは落とさない
    assert broad["terms"] == ["mv sample nothing here", "mv sample nothing"]
    assert broad["matched_by"] == "none" and broad["sections"] == [] and broad["chars_total"] == 0
    assert [row["heading"] for row in broad["toc"]][:2] == ["見本", "準備（mv sample prep）"]


def test_large_sections_shrink_to_matching_blocks_and_table_rows(sample_root):
    operation = {"id": "model3d.paint.line", "kind": "operation",
                 "entrypoint": {"argv": ["model3d", "run", "RECIPE"], "recipe_operation": "paint.line",
                                "docs": "docs/sample.md"}}
    whole = docs_reader.excerpt_for_item(operation)
    assert whole["matched_by"] == "body" and whole["sections"][0]["text"].startswith("## 描く")
    small = docs_reader.excerpt_for_item(operation, max_chars=60)                    # 節が上限を超えるときは表の行だけ
    table = small["sections"][0]
    assert table["text"] == "| 操作 | 内容 |\n|---|---|\n| `paint.line` | 線を描く |"
    assert table["line"] == 29 and table["heading"] == "描く" and table["heading_path"] == ["見本", "描く"]   # line は当たった行
    assert small["chars_total"] <= 60 and small["truncated"] is False

    paragraph = docs_reader.excerpt_for_item(_command("mv", "sample", "draw"), max_chars=40)
    assert paragraph["sections"][0]["text"] == "準備の本文。`mv sample draw` はここでは触れるだけ。"


def test_long_heading_sections_are_cut_and_the_rest_is_listed(sample_root):
    result = docs_reader.excerpt_for_item(_command("mv", "sample", "prep"), max_chars=90)   # 90 字目は囲みの中
    assert result["truncated"] is True and result["chars_total"] <= 90
    assert result["sections"][0]["text"] == "## 準備（`mv sample prep`）\n\n準備の本文。`mv sample draw` はここでは触れるだけ。"
    assert all(set(row) == {"heading", "line", "chars"} for row in result["more"])
    assert [(row["heading"], row["line"]) for row in result["more"]] == [("準備（mv sample prep）", 9), ("細かい準備", 18)]
    assert result["more"][1]["chars"] == len("### 細かい準備\n\n細部。")


def test_workflows_read_small_files_whole_and_search_large_ones(sample_root):
    flow = {"id": "workflow.sample_draw", "kind": "workflow", "docs": "docs/sample.md", "aliases": ["描く前に"]}
    whole = docs_reader.excerpt_for_item(flow)
    assert whole["matched_by"] == "whole_file" and whole["sections"][0]["text"] == SAMPLE.rstrip("\n")
    searched = docs_reader.excerpt_for_item(flow, max_chars=100)
    assert searched["matched_by"] == "heading" and searched["terms"] == ["sample_draw", "描く前に"]
    assert [section["heading"] for section in searched["sections"]] == ["描く前に"]


def test_spacing_and_word_boundaries_in_matching():
    assert docs_reader._contains(docs_reader.normalize("本編の timeline から縦の Shorts を作る"),
                                 docs_reader.normalize("縦のShortsを作る"))
    assert not docs_reader._contains(docs_reader.normalize("`check.vrm_roll`"), "check.vrm")
    assert not docs_reader._contains(docs_reader.normalize("check.vrm.extra"), "check.vrm")
    assert docs_reader._contains(docs_reader.normalize("（`model3d.check.vrm`）"), "check.vrm")
    assert docs_reader._contains("mv fx timeline render", "mv fx timeline")
    assert not docs_reader._contains("mv export-brief", "mv export")


# ---- 2026-12-01 の見直し: 一覧の行のリンク・workflow の工程・当たらない項目を残さない ----

def test_github_anchor_matches_the_links_written_in_docs():
    assert docs_reader.github_anchor("色の数を、絵の組で比べる（check.colors）") == "色の数を絵の組で比べるcheckcolors"
    assert docs_reader.github_anchor("部品の一覧と uv の伸び") == "部品の一覧と-uv-の伸び"
    assert docs_reader.github_anchor("timeline（複数のショットをつなぐ・fx-timeline/0.2）") == "timeline複数のショットをつなぐfx-timeline02"
    doc = docs_reader.parse_document("docs/x.md", "# A\n\n## 同じ\n\n## 同じ\n")
    assert doc.anchors["同じ"] == 1 and doc.anchors["同じ-1"] == 2


@pytest.mark.parametrize("name", [
    "README.md", "docs/getting-started.md", "docs/setup.md", "docs/model3d.md",
    *(p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "docs/model3d").glob("*.md"))),
])
def test_starting_points_link_to_existing_files_and_sections(name):
    """入口から別の資料へ移動する相対リンクも追う。外部ページには接続しない。"""
    source = ROOT / name
    doc = docs_reader.parse_document(name, source.read_text(encoding="utf-8"))
    for row, line in enumerate(doc.lines):
        if doc.fence_of[row] is not None:
            continue
        for href in re.findall(r"\]\(([^)\s]+)\)", line):
            link = urlsplit(href)
            if link.scheme or link.netloc:
                continue
            path = (source.parent / unquote(link.path)).resolve() if link.path else source
            assert path.is_relative_to(ROOT) and path.exists(), (name, row + 1, href)
            if link.fragment and path.suffix == ".md":
                target = docs_reader.parse_document(path.name, path.read_text(encoding="utf-8"))
                assert unquote(link.fragment) in target.anchors, (name, row + 1, href)


def test_every_link_inside_docs_points_to_a_heading_of_the_same_file():
    """資料の中の [文](#アンカー) は、どれも同じ資料の見出しに当たる（一覧の行からリンク先の節を引く前提）。"""
    unresolved, total = [], 0
    for path in sorted((ROOT / "docs").rglob("*.md")):
        doc = docs_reader.load_document(path.relative_to(ROOT).as_posix())
        for row, line in enumerate(doc.lines):
            if doc.fence_of[row] is not None:
                continue
            for anchor in docs_reader._ANCHOR_LINK.findall(line):
                total += 1
                if docs_reader.unquote(anchor) not in doc.anchors:
                    unresolved.append((doc.file, row + 1, anchor))
    assert total >= 100 and unresolved == []


def test_an_operation_named_in_a_table_row_brings_the_linked_section_first(catalog):
    """本文でしか当たらない操作でも、一覧の行がリンクする本命の節を先に出す（前のほうの触れただけの言及で埋めない）。"""
    _need_model3d(catalog)
    result = docs_reader.excerpt_for_item(get_item(catalog, "model3d.render.stage"))
    assert result["matched_by"] == "link"
    assert result["sections"][0]["heading"] == "舞台で描く"


def test_a_workflow_without_a_name_match_falls_back_to_its_steps(catalog):
    delivery = docs_reader.excerpt_for_item(get_item(catalog, "workflow.delivery"))
    assert delivery["matched_by"] == "steps" and "mv deliver join" in delivery["terms"]
    assert any("mv deliver split" in section["heading"] for section in delivery["sections"])
    assert delivery["chars_total"] >= docs_reader.THIN_WORKFLOW_CHARS


def test_no_catalog_item_points_to_docs_that_never_mention_it(catalog):
    """カタログが指す資料は、その道具に触れていること（触れていなければ、資料か参照を直す）。"""
    missing = [item["id"] for item in _items(catalog)
               if docs_reader.item_docs(item) and docs_reader.excerpt_for_item(item)["matched_by"] == "none"]
    assert missing == []


def test_several_ids_come_back_in_one_call_without_repeating_a_section(catalog, monkeypatch, capsys):
    monkeypatch.setattr(capabilities_cli, "build_catalog", lambda: catalog)
    code, envelope = _json(capsys, "--compact", "docs", "mv.deliver.join", "mv.deliver.split", "mv.deliver.join")
    assert code == 0 and envelope["ok"] is True
    result = envelope["result"]
    assert result["schema_version"] == "orpheus-docs-excerpts/0.1" and result["count"] == 3
    assert [one["id"] for one in result["results"]] == ["mv.deliver.join", "mv.deliver.split", "mv.deliver.join"]
    assert result["chars_total"] == sum(one["chars_total"] for one in result["results"])
    first, again = result["results"][0], result["results"][2]
    assert first["sections"] and again["sections"] == []                       # 同じ節は 2 回目から本文を出さない
    assert {row["shown_with"] for row in again["repeated"]} == {"mv.deliver.join"}
    code = capabilities_cli.main(["docs", "mv.deliver.join", "mv.deliver.split", "--text"])
    text = capsys.readouterr().out
    assert code == 0 and "<!-- id: mv.deliver.join -->" in text and "<!-- id: mv.deliver.split -->" in text


def test_section_toc_and_paths_take_a_single_target(capsys):
    for argv in (["docs", "docs/deliver.md", "docs/gate.md", "--toc"],
                 ["docs", "docs/deliver.md", "mv.deliver.join", "--section", "x"],
                 ["docs", "mv.deliver.join", "mv.deliver.split", "--toc"]):
        code, envelope = _json(capsys, *argv)
        assert code == 2 and envelope["error"]["code"] == "ARGUMENT_ERROR", argv
