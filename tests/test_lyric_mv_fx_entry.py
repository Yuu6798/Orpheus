"""A new MV request must lead to the public fx route while old IDs stay stable."""
from copy import deepcopy
from pathlib import Path

import pytest

from orpheus_catalog.capabilities_cli import brief_item
from orpheus_catalog.capability_catalog import build_catalog, get_item, search_catalog, validate_catalog
from orpheus_catalog.docs_reader import excerpt_for_item


@pytest.mark.parametrize("query", ["歌詞付きのMVを作りたい", "歌詞付きMV", "既存の資産で短い歌詞MVを作る", "リリックビデオ"])
def test_new_lyric_request_reaches_the_public_fx_recipe(query):
    catalog = build_catalog()
    first = search_catalog(catalog, query, limit=1)["results"][0]["item"]
    assert first["id"] == "workflow.lyric_mv_fx"
    assert first["maturity"] == "verified" and first["route_status"] == "active"
    assert first["docs"] == "docs/recipes/lyric-mv.md"
    assert first["starters"][0]["commands"][-1][4] == "examples/fx_mv/run.py"


def test_frozen_route_remains_stable_and_explicitly_addressable():
    catalog = build_catalog()
    old = get_item(catalog, "workflow.lyric_mv")
    first = search_catalog(catalog, old["id"], limit=1)["results"][0]["item"]
    assert first["id"] == old["id"] and first["maturity"] == "stable"
    brief = brief_item(first)
    assert brief["route_status"] == "frozen"
    assert brief["alternatives"][0]["id"] == "workflow.lyric_mv_fx"
    assert "Remotion" in brief["alternatives"][0]["scope"]
    assert old["starters"][0]["commands"][-1][4] == "examples/workflow/run.py"
    requested_engine = search_catalog(catalog, "Remotionで歌詞MV", limit=1)["results"][0]["item"]
    assert requested_engine["id"] == old["id"]


@pytest.mark.parametrize("query", [
    "カット表から歌詞付きMVの下書き", "歌詞時刻とカット表から確認用の動画を作る",
    "歌詞つきの MV の下書きを作りたい", "lyric MV draft", "素材から MV の下書き（確認用の動画）を作る",
])
def test_prepared_draft_request_reaches_the_short_guide(query):
    catalog = build_catalog(runtime=False)
    workflow = search_catalog(catalog, query, limit=1)["results"][0]["item"]
    assert workflow["id"] == "workflow.lyric_mv_draft"
    assert workflow["route_status"] == "active" and workflow["maturity"] == "verified"
    assert workflow["steps"][0]["capability"] == "mv.fx.draft"
    assert workflow["starters"][0]["commands"][-1][3:6] == ["mv", "fx", "draft"]
    assert "OUT/draft.mp4" in workflow["starters"][0]["expected_outputs"]


def test_draft_communicates_dependencies_and_keeps_the_full_workflow_available():
    from orpheus_catalog.capability_catalog import _installed_starters

    catalog = build_catalog(runtime=False)
    for query, expected in [("歌詞付きMVの下書きから納品まで", "workflow.lyric_mv_fx"),
                            ("Remotionで歌詞付きMVの下書き", "workflow.lyric_mv"),
                            ("歌詞の出方を調整したい", "mv.lyric-motion"),
                            ("字幕の出方", "mv.lyric-motion"),
                            ("下書きの字幕の出方", "mv.fx.draft"),
                            ("カットをまたぐ字幕の位置", "mv.fx.draft"),
                            ("mv fx draft", "mv.fx.draft"),
                            ("試写のコピー", "mv.fx.draft-copy"),
                            ("口パクの下書き", "mv.mora-draft")]:
        assert search_catalog(catalog, query, limit=1)["results"][0]["item"]["id"] == expected
    workflow = get_item(catalog, "workflow.lyric_mv_draft")
    cli = get_item(catalog, "mv.fx.draft")
    copy = get_item(catalog, "mv.fx.draft-copy")
    assert copy["entrypoint"]["docs"] == workflow["docs"]
    assert copy["requires"]["extras"] == []
    assert copy["requires"]["network"]["mode"] == copy["requires"]["external_process"]["mode"] == "never"
    assert copy["requires"]["tools"] == []
    assert _installed_starters(workflow)[0]["commands"] == [
        ["orpheus-mv", "fx", "draft", "MATERIAL", "OUT", "--font", "FONT"]]
    assert cli["requires"]["extras"] == ["fx"]
    assert cli["requires"]["tools"] == ["ffmpeg"]
    assert cli["requires"]["network"]["mode"] == "never"
    effect = cli["requires"]["external_process"]
    assert effect["mode"] == "always" and "--sheet-only" in effect["note"]
    root = Path(__file__).resolve().parents[1]
    assert workflow["docs"] == "docs/recipes/lyric-mv-draft.md"
    assert len((root / workflow["docs"]).read_text(encoding="utf-8")) <= 4000
    assert excerpt_for_item(workflow, root=root)["matched_by"] == "whole_file"


def test_route_preference_needs_an_explicit_link_and_keeps_unrelated_order():
    catalog = deepcopy(build_catalog())
    old = get_item(catalog, "workflow.lyric_mv")
    new = get_item(catalog, "workflow.lyric_mv_fx")
    query = "歌詞の動画を今すぐ仕上げたい"
    old["aliases"] = [query]
    new["aliases"] = ["歌詞の動画"]
    old.pop("alternatives")
    before = search_catalog(catalog, query, limit=100)["results"]
    ids_before = [row["item"]["id"] for row in before]
    assert ids_before.index(old["id"]) < ids_before.index(new["id"])
    old["alternatives"] = [{"id": new["id"], "scope": "same purpose"}]
    after = search_catalog(catalog, query, limit=100)["results"]
    ids_after = [row["item"]["id"] for row in after]
    assert ids_after.index(new["id"]) < ids_after.index(old["id"])
    related = {old["id"], new["id"]}
    assert [(i, v) for i, v in enumerate(ids_before) if v not in related] == [
        (i, v) for i, v in enumerate(ids_after) if v not in related]
    new["availability"]["runnable"] = False
    blocked = search_catalog(catalog, query, limit=100)["results"]
    assert [row["item"]["id"] for row in blocked] == ids_before


@pytest.mark.parametrize(("query", "expected"), [
    ("一枚の画像から動画を作る", "workflow.one_image"),
    ("目の破綻を確認して直したい", "workflow.eye_rebuild"),
    ("動画の破綻を探す", "workflow.inspect_and_repair"),
])
def test_other_goals_keep_their_existing_route(query, expected):
    assert search_catalog(build_catalog(), query, limit=1)["results"][0]["item"]["id"] == expected


def test_recipe_is_short_and_available_through_the_docs_command():
    root = Path(__file__).resolve().parents[1]
    content = (root / "docs/recipes/lyric-mv.md").read_text(encoding="utf-8")
    assert len(content) <= 4000
    result = excerpt_for_item(get_item(build_catalog(), "workflow.lyric_mv_fx"), root=root)
    assert result["matched_by"] == "whole_file"


def test_route_alternatives_cannot_silently_point_to_missing_ids():
    catalog = build_catalog()
    get_item(catalog, "workflow.lyric_mv")["alternatives"] = [{"id": "workflow.missing", "scope": "same purpose"}]
    report = validate_catalog(catalog)
    assert any(row["code"] == "UNKNOWN_ROUTE_ALTERNATIVE" for row in report["errors"])


def test_cli_search_limit_one_preserves_frozen_route_when_active_alternative_is_blocked(monkeypatch, capsys):
    import json

    from orpheus_catalog import capabilities_cli, runtime

    def fake_apply_runtime(catalog, *, probe=None, targets=None):
        by_id = {item["id"]: item for key in ("capabilities", "workflows") for item in catalog[key]}
        for target in (by_id if targets is None else targets):
            if target not in by_id:
                continue
            blocked = target == "workflow.lyric_mv_fx"
            by_id[target]["availability"].update(
                runnable=not blocked,
                blocked_by=[{"id": "fx", "status": "fail", "reason": "blocked"}] if blocked else [],
                runtime_check="discovery",
            )
        return {}

    monkeypatch.setattr(runtime, "apply_runtime", fake_apply_runtime)
    for argv in (
        ["search", "リリックビデオ", "--kind", "workflow", "--limit", "1"],
        ["workflows", "--query", "リリックビデオ", "--limit", "1"],
    ):
        assert capabilities_cli.main(argv) == 0
        payload = json.loads(capsys.readouterr().out)
        top = payload["result"]["results"][0]["item"]
        assert top["id"] == "workflow.lyric_mv"
        assert top["availability"]["runnable"] is True
