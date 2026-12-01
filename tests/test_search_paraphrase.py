"""orpheus search の言い換え（制作の言葉で道具を探す）のテスト。

試験問題（tests/data/search_paraphrase_eval.json）は、言い換えを足す前に固定した 63 問（dev 32・test 31）。
言い換えは dev だけを見て足し、test は最後に 1 回測った（docs/evaluations.md「測る前に決めたこと」、記録は
eval.search.paraphrase.2026-12-01）。下の下限は、測った値（dev 27・test 18）より 2 問だけ低くした回帰の止め。
問いを書き換えるときは、SHA-256 の照合が落ちるので、新しい集合として記録し直す。
"""
import hashlib
import json
from pathlib import Path

import pytest

from orpheus_catalog import _capability_catalog_impl as impl
from orpheus_catalog import search_index
from orpheus_catalog.capability_catalog import build_catalog, search_catalog

EVAL = Path(__file__).parent / "data" / "search_paraphrase_eval.json"
FROZEN_SHA256 = "e478526a10ed751c56c0ab8044d8cb24b55857563894c10de4922180698ad134"
FLOOR = {"dev": 25, "test": 16}


@pytest.fixture(scope="module")
def catalog():
    return build_catalog()


def _hits(catalog, split):
    queries = [q for q in json.loads(EVAL.read_text(encoding="utf-8"))["queries"] if q["split"] == split]
    hit3 = empty = 0
    for query in queries:
        ids = [row["item"]["id"] for row in search_catalog(catalog, query["query"], limit=3)["results"]]
        hit3 += any(i in query["targets"] for i in ids)
        empty += not ids
    return len(queries), hit3, empty


def test_the_frozen_set_is_unchanged():
    assert hashlib.sha256(EVAL.read_bytes()).hexdigest() == FROZEN_SHA256


@pytest.mark.parametrize("split", ["dev", "test"])
def test_production_words_find_the_tool_in_the_top_three(catalog, split):
    if not all(component["available"] for component in catalog["components"].values()):
        pytest.skip("model3d などが無い環境では正解の一部がカタログに出ない")
    n, hit3, empty = _hits(catalog, split)
    assert n > 0 and hit3 >= FLOOR[split], (split, hit3, n)
    assert empty == 0


def test_bigrams_and_expansion():
    assert search_index.bigrams("縦にしたら Shorts") == ["縦に", "にし", "した", "たら", "sh", "ho", "or", "rt", "ts"]
    assert "一枚の画像" in search_index.expand("1枚絵")                      # 言い換えは足すだけ
    assert search_index.expand("1枚絵").startswith("1枚絵")
    assert "確認表" in search_index.expand("字幕が歌とずれてる")              # 2 つがそろったときだけの組
    assert "確認表" not in search_index.expand("字幕を入れたい")


def test_the_index_prefers_items_whose_text_shares_rare_pairs(monkeypatch, tmp_path):
    (tmp_path / "docs").mkdir()                                              # 資料の無い所: 資料なしで数える
    monkeypatch.setenv("ORPHEUS_DOCS_ROOT", str(tmp_path))
    items = [{"id": "a.cut", "summary": "カットをつなぐ", "aliases": [], "tags": [], "entrypoint": {"docs": "docs/x.md"}},
             {"id": "b.face", "summary": "顔の見切れを数える", "aliases": ["顔の位置"], "tags": [], "entrypoint": {"docs": "docs/x.md"}},
             {"id": "c.other", "summary": "音を付ける", "aliases": [], "tags": []}]
    index = search_index.Index(items)
    scores = index.scores("顔が見切れてる")
    assert max(scores, key=scores.get) == "b.face" and "c.other" not in scores


def test_the_index_is_reused_for_the_same_catalog(catalog):
    assert search_index.index_for(catalog) is search_index.index_for(catalog)
    assert search_index.index_for({"capabilities": [], "workflows": []}) is not search_index.index_for(catalog)


def test_a_short_alias_inside_a_long_question_counts_less():
    item = {"id": "x.export", "kind": "command", "summary": "", "aliases": ["書き出し"], "tags": [], "availability": {}}
    whole, _ = impl._score("書き出し", item)
    inside, _ = impl._score("書き出し前の最終チェックをしたい", item)
    assert whole > inside > 0
