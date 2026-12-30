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


def test_sway_score_is_an_experimental_candidate_outside_the_render_workflow():
    index = catalog.build_catalog()
    item = catalog.get_item(index, "daedalus.score")
    assert item["maturity"] == "experimental"
    assert item["inputs"] == ["plan", "target"]
    assert item["outputs"] == ["score.json", "preview.npz", "report.json"]
    assert item["entrypoint"]["argv"][-2:] == ["daedalus", "score"]
    assert "daedalus.score" not in {step["capability"] for step in catalog.get_item(index, "workflow.daedalus")["steps"]}


def test_sway_score_schema_covers_discovery_and_edited_replay():
    import json
    from pathlib import Path

    from jsonschema import Draft202012Validator

    from orpheus_catalog import formats

    sample = Path(__file__).parents[1] / "tools/daedalus/examples/score.json"
    observations = json.loads(sample.read_text(encoding="utf-8"))
    validator = Draft202012Validator(formats.schema("daedalus-sway-score")["schema"])
    validator.validate(observations)
    replay = {k: v for k, v in observations.items() if k not in ("observations", "check")}
    replay.update(frames=481, coefficients={"cos(1.00Hz)": 0.04, "phrase4s(phase=0.20s)": 0.02,
                                            "accent(t=1.20s)": -0.006})
    validator.validate(replay)
    assert not validator.is_valid(observations | replay)
    assert not validator.is_valid(replay | {"check": []})
    assert not validator.is_valid(replay | {"coefficients": {"other": 0.01}})
    assert not validator.is_valid(observations | {"pins": [[-1, 8, 0]]})
