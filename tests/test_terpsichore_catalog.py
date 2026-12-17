"""The motion tool must stay discoverable without importing its Python environment."""

from orpheus_catalog import capability_catalog as catalog
from orpheus_catalog.capability_workflows import WORKFLOWS


def test_terpsichore_uses_a_separate_project_and_existing_model3d_entrypoint():
    index = catalog.build_catalog()
    result = catalog.search_catalog(index, "Terpsichore", limit=1)["results"][0]["item"]
    assert result["id"] == "workflow.terpsichore"
    assert result["maturity"] == "experimental"
    assert result["docs"] == "docs/terpsichore.md"
    assert [s["capability"] for s in result["steps"]] == ["model3d.run"]
    starter, = result["starters"]
    assert starter["assets"] == "generated-synthetic"
    assert starter["commands"][2] == [
        "uv", "run", "--no-sync", "--project", "tools/terpsichore", "terpsichore", "demo", "PROJECT_DIR",
    ]
    assert starter["commands"][-1] == ["uv", "run", "--no-sync", "model3d", "run", "PROJECT_DIR/recipe.json"]


def test_source_only_motion_demo_is_not_suggested_by_the_installed_cli():
    workflow = next(w for w in WORKFLOWS if w["id"] == "workflow.terpsichore")
    assert catalog._installed_starters(workflow) == []
