"""Discover the independent source project without importing either 3D environment."""

from orpheus_catalog import capability_catalog as catalog


def test_daedalus_demo_is_synthetic_and_keeps_the_external_run_boundary():
    index = catalog.build_catalog()
    workflow = catalog.search_catalog(index, "Daedalus", limit=1)["results"][0]["item"]
    assert workflow["id"] == "workflow.daedalus"
    assert workflow["maturity"] == "experimental"
    assert catalog.get_item(index, "daedalus.demo")["maturity"] == "experimental"
    assert workflow["docs"] == "docs/daedalus.md"
    assert [s["capability"] for s in workflow["steps"] if s["required"]] == ["daedalus.build", "daedalus.verify"]
    starter, = workflow["starters"]
    assert starter["assets"] == "generated-synthetic"
    command = ["uv", "run", "--no-sync", "--project", "tools/daedalus", "daedalus"]
    assert starter["commands"][-3:] == [
        [*command, "demo", "PROJECT_DIR", "--detailed"],
        [*command, "recipe", "PROJECT_DIR/spec.json", "PROJECT_DIR/recipe.json"],
        ["uv", "run", "--no-sync", "model3d", "run", "PROJECT_DIR/recipe.json"],
    ]
    assert catalog._installed_starters(workflow) == []
