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
    validator = Draft202012Validator(formats.schema("daedalus-sway-score/0.1")["schema"])
    validator.validate(observations)
    replay = {k: v for k, v in observations.items() if k not in ("observations", "check")}
    replay.update(frames=481, coefficients={"cos(1.00Hz)": 0.04, "phrase4s(phase=0.20s)": 0.02,
                                            "accent(t=1.20s)": -0.006})
    validator.validate(replay)
    assert not validator.is_valid(observations | replay)
    assert not validator.is_valid(replay | {"check": []})
    assert not validator.is_valid(replay | {"coefficients": {"other": 0.01}})
    assert not validator.is_valid(observations | {"pins": [[-1, 8, 0]]})


def test_v1_sway_schema_handles_shooting_drives_pins_and_explicit_horizons():
    import json
    from pathlib import Path

    from jsonschema import Draft202012Validator

    from orpheus_catalog import formats

    sample = Path(__file__).parents[1] / "tools/daedalus/examples/score_v1.json"
    source = json.loads(sample.read_text(encoding="utf-8"))
    current = formats.schema("daedalus-sway-score")
    assert current["version"] == "1.0"
    validator = Draft202012Validator(current["schema"])
    validator.validate(source)
    replay = {k: v for k, v in source.items() if k not in ("observations", "check", "observed_frames")}
    validator.validate(replay | {"coefficients": {"cos(1.00Hz)": 0.04}, "boundary": "periodic", "laps": 2})
    validator.validate(replay | {"drive_m": [0.0] * 960, "profile": "sway", "wall": None})
    validator.validate(
        source | {"branch_fallback": True, "ood_threshold_mm": 5.0, "lookahead_s": 1.0}
    )
    validator.validate(
        replay | {"drive_m": [0.0] * 960, "settled_until_s": 2.0, "settled_until_tick": 480}
    )
    for invalid in (
        {"laps": 2}, {"profile": "sway"}, {"boundary": "periodic"}, {"drive_m": [0, 0]},
        {"coefficients": {}}, {"wall": {"links": [1, 1], "lower_m": -0.2}},
        {"observations": [[0, 8, 1]]}, {"frames": 14401},
        {"branch_fallback": "yes"}, {"ood_threshold_mm": -1}, {"lookahead_s": -0.5},
        {"settled_until_tick": -1},
    ):
        assert not validator.is_valid(source | invalid)
    assert not validator.is_valid(replay | {"drive_m": [0.0] * 960, "check": []})
    assert not validator.is_valid(replay | {"coefficients": {"free-text": .02}})
    assert not validator.is_valid(source | {"schema_version": "daedalus-sway-score/0.1"})


def test_terpsichore_track_has_one_unambiguous_unit_for_all_source_points():
    from jsonschema import Draft202012Validator

    from orpheus_catalog import formats

    track = dict(schema_version="terpsichore-sway-track/1.0", shot_id=1, source_sha256="a" * 64, limit_m=.5)
    validator = Draft202012Validator(formats.schema("terpsichore-sway-track")["schema"])
    validator.validate(track | {"pins": [[0, 1, 0], [1, -1, .02]]})
    projection = dict(axis_xy=[1, 0], metres_per_pixel=.001)
    pixels = track | {"projection": projection, "observations": [[0, 1, 640, 360, 620, 350]]}
    validator.validate(pixels)
    assert not validator.is_valid(pixels | {"pins": [[0, 1, 0]]})
    assert not validator.is_valid(pixels | {"wall": {"lower_m": -0.22, "links": [9]}})
    assert not validator.is_valid(track | {"check": [[0, 2, 0]]})
    assert not validator.is_valid(track | {"observations": [[0, 1, 640, 360, 620, 350]]})
