"""The source scene's fps may differ from the intended choreography."""

import pytest
from model3d import executor
from model3d.io import atomic_json, read_json


def _recipe(tmp_path, source_fps, dance):
    recipe = tmp_path / "recipe.json"
    data = {
        "schema_version": "model3d-bone-path/0.1",
        "unit": "m",
        "frames": list(range(1, 21)),
        "bones": {},
        "points": {"hips": [[0.0, 0.0, 1.0]] * 20},
    }
    if source_fps is not None:
        data["fps"] = source_fps
    atomic_json(tmp_path / "path.json", data)
    atomic_json(recipe, {
        "schema_version": "model3d-recipe/0.1", "name": "beats",
        "inputs": {"path": {"path": "path.json"}},
        "steps": [{
            "id": "beats", "operation": "plan.motion_marks", "inputs": {"path": "$inputs.path"},
            "parameters": {"dance": dance, "hits": [0.5]}, "outputs": {"marks": "marks.json"},
        }],
    })
    return recipe


def _run(recipe):
    result = executor.run_recipe(recipe, recipe.parent / "runs")
    assert result["status"] == "succeeded", result.get("error")
    step = result["steps"]["beats"]
    marks = read_json(step["artifacts"]["marks"])
    return step["reused_from"], marks["hits"][0]["frame"], result["warnings"]


def test_implicit_fps_warns_on_mismatch_and_reuse(tmp_path):
    recipe = _recipe(tmp_path, 10, {"frame0": 1})
    for reuse in (False, True):
        reused_from, frame, warnings = _run(recipe)
        assert bool(reused_from) is reuse
        assert frame == 16  # Preserve the historical default of 30 fps.
        assert len(warnings) == 1
        assert all(part in warnings[0] for part in ("beats", "10", "30", "dance.fps"))


@pytest.mark.parametrize(("source", "dance", "frame"), [
    (30, {}, 16), (None, {}, 16), (10, {"fps": 10}, 6), (10, {"fps": 30}, 16),
])
def test_explicit_matching_or_unknown_rate_is_quiet(tmp_path, source, dance, frame):
    recipe = _recipe(tmp_path, source, dance)
    assert _run(recipe) == (None, frame, [])
