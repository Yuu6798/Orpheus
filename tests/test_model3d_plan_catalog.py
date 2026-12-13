"""The optional planner is discoverable only when the installed model3d supports it."""
import sys
from types import ModuleType

import pytest

from orpheus_catalog import capability_catalog as catalog
from orpheus_catalog import docs_reader


def test_no_plan_advertised_for_older_registry(monkeypatch):
    older = ModuleType("model3d.ops")
    older.describe = lambda: []
    monkeypatch.setitem(sys.modules, "model3d.ops", older)
    _, items = catalog._model3d_capabilities()
    assert [i["id"] for i in items] == ["model3d.run"]


def test_plan_entry_uses_local_recipe_and_does_not_inherit_run_requirements():
    pytest.importorskip("model3d.ops")
    items = catalog.build_catalog(runtime=False)
    plan = catalog.get_item(items, "model3d.plan")
    assert plan["entrypoint"]["argv"] == ["model3d", "plan", "RECIPE"]
    assert plan["requires"]["tools"] == []
    for effect in ("network", "external_process"):
        assert plan["requires"][effect]["mode"] == "never"
        assert catalog.get_item(items, "model3d.run")["requires"][effect]["mode"] == "recipe-defined"
    assert "model3d plan" in docs_reader.excerpt_for_item(plan)["sections"][0]["heading"]
    for query in ("3Dレシピを実行せず確認", "3Dレシピの設定ミスを調べる", "レシピの実行順を知りたい",
                  "3D レシピで起動する外部プログラムと通信の確認"):
        assert catalog.search_catalog(items, query, limit=1)["results"][0]["item"]["id"] == "model3d.plan"
    for query, wanted in (("3Dレシピを実行する", "model3d.run"), ("外部プログラムを呼び出す", "model3d.external.run")):
        assert catalog.search_catalog(items, query, limit=1)["results"][0]["item"]["id"] == wanted
